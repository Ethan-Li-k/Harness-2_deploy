"""T040: summarise the kp_t1 runs (data-efficiency table). usage: python3 summarize.py <runs dir> [run ...]"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = sys.argv[2:] or ["e16", "e32", "e64", "e128", "eall", "eall_cj", "v6r_e32", "v6r_all"]
rows = []
for n in names:
    f = root / n / "train.log"
    if not f.is_file():
        continue
    L, S, done = [], None, False
    for line in open(f):
        if line.startswith('{"it"'):
            L.append(json.loads(line))
        elif line.startswith('{"setup"'):
            S = json.loads(line)
        elif line.startswith('{"done"'):
            done = True
    if not L or S is None:
        continue
    ev = L[1:] or L
    b = min(ev, key=lambda r: r["real"]["px_med"])
    a = S["args"]
    rows.append(dict(run=n, init=Path(a["init"]).stem, aug=a["aug"], eps=S["setup"]["train_eps"], frames=S["setup"]["train_frames"],
                     it=L[-1]["it"], done=done, best_it=b["it"], real_med=b["real"]["px_med"], real_p90=b["real"]["px_p90"],
                     real_tip=b["real"]["tip_med"], real_hole=b["real"]["hole_med"], real_vis=b["real"]["vis_acc"],
                     clean_med=b["clean"]["px_med"], clean_p90=b["clean"]["px_p90"], it0_real=L[0]["real"]["px_med"]))
cols = ["run", "init", "aug", "eps", "frames", "it", "done", "best_it", "real_med", "real_p90", "real_tip", "real_hole", "real_vis",
        "clean_med", "clean_p90", "it0_real"]
print("| " + " | ".join(cols) + " |")
print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(r[c]) for c in cols) + " |")
json.dump(rows, open(root / "summary.json", "w"), indent=1)
