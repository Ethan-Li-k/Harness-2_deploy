"""T041: T3 copies of the T1 trial cards / config (franka, read T1 files, write NEW files only; never overwrites).
  plug      : queue/110-129, 140-146 (T1 protocol) -> queue/310-329, 340-346: tier T3, kp_url 26567, budget from t3/BUDGET_plug.txt
  insertkey : configs/t1_insertkey.yaml -> configs/t3_insertkey.yaml: KPNet port 26565 -> 26566, expect kp_t3_ik.pt
usage (robodojo/): $EVA_ENV_PREFIX/bin/python zs/t3/make_t3_cards.py [--force]
"""
import re
import sys
from pathlib import Path

import yaml

ZS = Path(__file__).resolve().parent.parent
force = "--force" in sys.argv


def budget(name):
    f = ZS / "t3" / name
    b = dict(real_images=0, teleop_episodes=0, human_3d_points=0, human_minutes=0, vlm_calls=0)
    if f.is_file():
        for k, v in re.findall(r"(\w+)=(\d+)", f.read_text()):
            b[k] = int(v)
    return b


def write(path, text):
    if path.exists() and not force:
        print("exists, skip", path.name)
        return
    path.write_text(text, encoding="utf-8")
    print("wrote", path.relative_to(ZS))


bp = budget("BUDGET_plug.txt")
for src in sorted((ZS / "queue").glob("1[1-4]?_plug_*.yaml")):
    c = yaml.safe_load(src.read_text(encoding="utf-8"))
    if c.get("task") != "plug" or c.get("tier") != "T1" or c.get("kind") != "plug_stages":
        continue
    n = int(str(c["id"]))
    if not (110 <= n <= 129 or 140 <= n <= 146):
        continue
    c["id"] = str(n + 200)
    c["tier"] = "T3"
    c["purpose"] = "T3 协议局（与 T1 卡 %d 同布局）：仿真学生 + T3 插头 KPNet（仿真帧 + 真机遥操帧）" % n
    c.setdefault("components", {})
    c["components"]["kp_url"] = "http://127.0.0.1:26567"
    c["components"]["kpnet"] = "T3 KPNet (sim + real teleop frames, lzk5090 zs-t3-20261115/models/kp_t3_plug.pt)"
    c["budget"] = bp
    write(ZS / "queue" / src.name.replace(str(n), str(n + 200), 1), yaml.safe_dump(c, allow_unicode=True, sort_keys=False))

t1 = (ZS / "configs" / "t1_insertkey.yaml").read_text(encoding="utf-8")
t3 = t1.replace("26565", "26566").replace("expect: kp_t1.pt", "expect: kp_t3_ik.pt")
t3 = ("# T041 T3 InsertKey 配置 = t1_insertkey.yaml 的副本（make_t3_cards.py 生成），只把 KPNet 换成 T3 版：端口 26566、权重 kp_t3_ik.pt\n"
      "# （仿真帧 + 真机遥操帧，CAD 刚体自动标签）。其余（学生、路由、预算、插入）与 T1 完全相同，便于对比。\n" + t3)
assert t3.count("26566") >= 2 and "kp_t3_ik.pt" in t3
write(ZS / "configs" / "t3_insertkey.yaml", t3)
