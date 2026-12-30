"""EXACT: fix the direct-HOME plan gate (gripper-gap rule capped like the link rule) + fall back to retrace on no plan."""
import sys, shutil
from pathlib import Path
for f in sys.argv[1:]:
    p = Path(f); s = p.read_text()
    shutil.copy2(p, str(p) + ".bak-reset1113")
    reps = [
        ("        ok = (worst[0] >= min(now[0], link_limit) - slack and worst[1] >= now[1] - slack\n",
         "        # EXACT 11-13: the gripper gap only has to stay >= now while it is below GRIP_SAFE_M (like the link\n"
         "        # rule). Uncapped, arms that ended farther apart than at HOME (54 cm vs ~44 cm, run 20261112_230033)\n"
         "        # made every plan fail by construction -> direct_home_end no_plan.\n"
         "        ok = (worst[0] >= min(now[0], link_limit) - slack and worst[1] >= min(now[1], GRIP_SAFE_M) - slack\n"),
        ("MILESTONES = (\"S1\", \"S2\", \"S3\")\n",
         "MILESTONES = (\"S1\", \"S2\", \"S3\")\n"
         "GRIP_SAFE_M = 0.15         # EXACT: direct-HOME plans may bring the grippers closer only while they stay >= this\n"),
        ("    if k == \"d\":\n        return direct_home(node, kin, back, keys, home_pose(), run, confirm=False)\n",
         "    if k == \"d\":\n"
         "        q, _, _, _, _ = node.snapshot()   # EXACT 11-13: no direct plan -> offer the retrace instead of giving up\n"
         "        if plan_direct_home(kin, q, home_pose(), back.max_step) is not None:\n"
         "            return direct_home(node, kin, back, keys, home_pose(), run, confirm=False)\n"
         "        run.event(\"direct_home_end\", status=\"no_plan\")\n"
         "        k = keys.ask(\"no safe straight-line HOME plan from here. o = open both grippers and retrace the path\"\n"
         "                     \" just driven, s = stay here\", \"osq\")\n"),
    ]
    for a, b in reps:
        assert s.count(a) == 1, (f, a[:60], s.count(a))
        s = s.replace(a, b)
    p.write_text(s)
    print("patched", f)
